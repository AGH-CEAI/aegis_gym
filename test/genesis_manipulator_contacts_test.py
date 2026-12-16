from types import SimpleNamespace

import torch as th

from aegis_gym.envs.manipulator.sim.genesis_manipulator import GenesisManipulator

NUM_ENVS = 3
SUBSTEPS = 4


def _manipulator(contacts_per_substep: list[list[bool]]) -> GenesisManipulator:
    """
    The manipulator with the simulation stubbed out: the robot touches the object in the given envs at
    each physics substep of the admittance step (one list per substep).
    """
    m = object.__new__(GenesisManipulator)
    m._num_envs = NUM_ENVS
    m.device = th.device("cpu")
    m._admittance_substeps = SUBSTEPS
    m._tracked_contacts, m._tracked_contacts_step = {}, -1
    m._teleport_step = -1
    m._pending_admittance = None
    sim = SimpleNamespace(cur_step_global=0)
    m._gs_scene = SimpleNamespace(sim=sim)
    m._apply_admittance_substep = lambda k: None
    m.get_ft_wrench = lambda raw_substep=False: th.zeros(NUM_ENVS, 6)
    m._robot_entity = SimpleNamespace(
        get_contacts=lambda with_entity, is_padded: {
            "valid_mask": th.tensor(
                contacts_per_substep[min(sim.cur_step_global, SUBSTEPS) - 1]
            ).unsqueeze(-1)
            if sim.cur_step_global > 0
            else th.zeros(NUM_ENVS, 1, dtype=th.bool)
        }
    )
    m.scene_step = lambda: setattr(sim, "cur_step_global", sim.cur_step_global + 1)
    return m


def test_a_contact_in_any_substep_counts_for_the_whole_policy_step():
    # env 0: touches in the 2nd substep only, env 1: in the last one, env 2: never
    contacts = [
        [False, False, False],
        [True, False, False],
        [False, False, False],
        [False, True, False],
    ]
    m = _manipulator(contacts)
    tee = SimpleNamespace(entity="tee")
    # the first query registers the object for the tracking
    assert m.get_contacts_with(tee).tolist() == [False, False, False]

    m.execute_admittance_substeps(m.scene_step)

    assert m.get_contacts_with(tee).tolist() == [True, True, False]


def test_a_teleported_env_has_no_contact():
    contacts = [[True, True, True]] * SUBSTEPS
    m = _manipulator(contacts)
    tee = SimpleNamespace(entity="tee")
    m.get_contacts_with(tee)
    m.execute_admittance_substeps(m.scene_step)

    # env 1 reset (teleported) after the last physics step
    m._teleport_step = th.tensor([-1, m._gs_scene.sim.cur_step_global, -1])

    assert m.get_contacts_with(tee).tolist() == [True, False, True]

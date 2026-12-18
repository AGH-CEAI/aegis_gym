from types import SimpleNamespace

from aegis_gym.config.types import EnvCfg
from aegis_gym.envs.scene.sim import genesis_scene
from aegis_gym.envs.scene.sim.genesis_scene import GenesisScene


def _table_material(monkeypatch, friction: float) -> SimpleNamespace:
    # Genesis needs `gs.init()` for its materials: the morph / surface / material are recorded instead
    fake_gs = SimpleNamespace(
        morphs=SimpleNamespace(Box=lambda **kw: SimpleNamespace(**kw)),
        surfaces=SimpleNamespace(Default=lambda **kw: SimpleNamespace(**kw)),
        materials=SimpleNamespace(Rigid=lambda **kw: SimpleNamespace(**kw)),
    )
    monkeypatch.setattr(genesis_scene, "gs", fake_gs)
    scene = object.__new__(GenesisScene)
    scene.table_size, scene.workbench_size = [0.55, 0.84, 0.818], [0.64, 1.0, 0.821]
    scene.table_friction = friction
    added = {}
    gs_scene = SimpleNamespace(
        add_entity=lambda morph, **kw: added.setdefault("table", kw | {"morph": morph})
    )
    scene._setup_create_table(gs_scene, show_cell=True)
    return added["table"]["material"]


def test_the_table_takes_its_friction_from_the_env_config(monkeypatch):
    material = _table_material(monkeypatch, 0.01)
    assert (material.friction, material.coup_friction) == (0.01, 0.01)


def test_the_table_friction_default_is_the_former_constant():
    assert EnvCfg.__dataclass_fields__["table_friction"].default == 0.6

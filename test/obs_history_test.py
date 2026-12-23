import pytest
import torch as th

from aegis_gym.envs.obs_history import ObsHistory


def _sample(*values: float) -> th.Tensor:
    return th.tensor(values).unsqueeze(-1)


def test_window_holds_the_last_steps_the_oldest_first():
    history = ObsHistory(3)

    assert history.read(_sample(1.0)).tolist() == [[1.0, 1.0, 1.0]]
    history.advance()
    assert history.read(_sample(2.0)).tolist() == [[1.0, 1.0, 2.0]]
    history.advance()
    assert history.read(_sample(3.0)).tolist() == [[1.0, 2.0, 3.0]]


def test_reading_twice_in_a_step_appends_once():
    history = ObsHistory(2)
    history.read(_sample(1.0))
    history.advance()

    first = history.read(_sample(2.0))

    assert th.equal(history.read(_sample(9.0)), first)


def test_restart_clears_only_the_given_envs():
    history = ObsHistory(2)
    history.read(_sample(1.0, 1.0))
    history.advance()
    history.restart(th.tensor([1]))

    assert history.read(_sample(2.0, 5.0)).tolist() == [[1.0, 2.0], [5.0, 5.0]]
    history.advance()
    assert history.read(_sample(3.0, 6.0)).tolist() == [[2.0, 3.0], [5.0, 6.0]]


def test_restart_from_zero_ignores_the_last_episodes_sample():
    history = ObsHistory(2, start_from_zero=True)

    assert history.read(_sample(4.0)).tolist() == [[0.0, 0.0]]
    history.advance()
    assert history.read(_sample(1.0)).tolist() == [[0.0, 1.0]]


def test_ema_filters_the_samples():
    history = ObsHistory(2, ema=0.25)
    history.read(_sample(0.0))
    history.advance()

    assert history.read(_sample(4.0)).tolist() == [[0.0, 1.0]]
    history.advance()
    assert history.read(_sample(4.0)).tolist() == [[1.0, 1.75]]


def test_restart_works_on_a_window_from_the_inference_mode():
    history = ObsHistory(2)
    with th.inference_mode():
        history.read(_sample(1.0))
    history.restart(th.tensor([0]))

    assert history.read(_sample(3.0)).tolist() == [[3.0, 3.0]]


@pytest.mark.parametrize(("length", "ema"), [(0, 1.0), (2, 0.0), (2, 1.5)])
def test_invalid_settings_are_rejected(length: int, ema: float):
    with pytest.raises(ValueError, match="history"):
        ObsHistory(length, ema=ema)

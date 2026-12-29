"""``CameraDelay``: per-env camera latency drawn at each reset (no simulator needed)."""

import pytest
import torch as th

from aegis_gym.envs.camera_delay import CameraDelay

N, CAMS = 4, 2


def frame(step: int) -> th.Tensor:
    """Features of all the cameras at ``step``: value ``100 * step + 10 * camera + env`` (rows camera-major)."""
    return th.tensor(
        [[100.0 * step + 10 * c + e] for c in range(CAMS) for e in range(N)],
        device="cpu",
    )


def run(delay: CameraDelay, steps: int, resets: dict[int, list[int]]):
    """Steps the delay as the env does (advance, resets, observation) and checks every output against the
    feature of ``max(t - d, episode start)``."""
    # the test's own tensors name their device too: one test runs with a foreign default device
    start = th.zeros(N, dtype=th.long, device="cpu")
    delay.reset(th.arange(N, device="cpu"))
    out = delay.apply(frame(0))
    assert th.equal(out, frame(0))  # the history starts at the first frame
    for t in range(1, steps):
        delay.advance()
        if t in resets:
            delay.reset(th.tensor(resets[t], device="cpu"))
            start[resets[t]] = t
        out = delay.apply(frame(t))
        for c in range(CAMS):
            for e in range(N):
                src = max(t - int(delay.delays[e]), int(start[e]))
                assert out[c * N + e].item() == 100 * src + 10 * c + e, (t, c, e)


def test_random_delay_per_env_and_history_restarts_at_reset():
    th.manual_seed(0)
    delay = CameraDelay(N, 0, 3, "cpu")
    run(delay, steps=12, resets={5: [1], 8: [0, 3]})
    assert set(delay.delays.tolist()) <= {0, 1, 2, 3}


def test_fixed_delay_shifts_by_k_steps():
    delay = CameraDelay(N, 2, 2, "cpu")
    run(delay, steps=8, resets={})
    assert delay.delays.tolist() == [2] * N


def test_repeated_calls_within_a_step_do_not_shift_the_history():
    delay = CameraDelay(N, 1, 1, "cpu")
    delay.reset(th.arange(N))
    delay.apply(frame(0))
    delay.advance()
    first = delay.apply(frame(1))
    again = delay.apply(
        frame(1)
    )  # e.g. get_observations() called twice for the same state
    assert th.equal(first, again) and th.equal(first, frame(0))


def test_keys_keep_separate_histories_with_the_same_delays():
    delay = CameraDelay(N, 1, 1, "cpu")
    delay.reset(th.arange(N))
    delay.apply(frame(0), key="z")
    delay.apply(-frame(0), key="zc")
    delay.advance()
    assert th.equal(delay.apply(frame(1), key="z"), frame(0))
    assert th.equal(delay.apply(-frame(1), key="zc"), -frame(0))


def test_names_its_device_when_the_default_device_differs():
    """Genesis sets the default torch device (cuda): nothing may be created on the default one."""
    previous = th.get_default_device()
    th.set_default_device("meta")
    try:
        delay = CameraDelay(N, 0, 3, "cpu")
        run(delay, steps=6, resets={3: [2]})
    finally:
        th.set_default_device(previous)


def test_rejects_invalid_ranges_and_row_counts():
    with pytest.raises(ValueError):
        CameraDelay(N, 2, 1, "cpu")
    with pytest.raises(ValueError):
        CameraDelay(N, -1, 1, "cpu")
    with pytest.raises(ValueError):
        CameraDelay(N, 0, 1, "cpu").apply(th.zeros(N + 1, 1))

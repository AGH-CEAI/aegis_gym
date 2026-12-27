from collections import deque
from types import SimpleNamespace

import pytest
import torch as th

import aegis_gym.config  # noqa: F401
from aegis_gym.runners.bc_runner import BehaviorCloningRunner
from aegis_gym.runners.console_progress import (
    TrainingProgress,
    format_duration,
    format_report,
)


class _Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def test_format_duration():
    assert format_duration(5) == "0:00:05"
    assert format_duration(3723.4) == "1:02:03"
    assert format_duration(26 * 3600 + 61) == "1d 2:01:01"
    assert format_duration(-1) == "0:00:00"


def test_eta_from_the_whole_iterations():
    clock = _Clock()
    progress = TrainingProgress(start_iter=0, end_iter=10, clock=clock)
    for it, seconds in enumerate((4, 4, 10)):  # the last one with an evaluation
        progress.start_iteration(it)
        clock.now += seconds
    progress.start_iteration(3)
    assert progress.last_iteration_time == 10
    assert progress.iteration_time == pytest.approx(6)
    assert progress.eta == pytest.approx(6 * 6)  # the iterations 5 to 10 of 1 to 10
    assert progress.elapsed == pytest.approx(18)
    assert progress.header() == "Iteration 4/10 (40.0%)"


def test_eta_in_the_first_and_after_the_last_iteration():
    clock = _Clock()
    progress = TrainingProgress(start_iter=0, end_iter=3, clock=clock)
    progress.start_iteration(0)
    clock.now += 2
    assert progress.eta == pytest.approx(4)
    for it in (1, 2):
        progress.start_iteration(it)
        clock.now += 2
    assert progress.eta == 0


def test_eta_follows_the_window():
    clock = _Clock()
    progress = TrainingProgress(start_iter=0, end_iter=100, window=5, clock=clock)
    for it in range(20):
        progress.start_iteration(it)
        clock.now += 1 if it < 10 else 3
    progress.start_iteration(20)
    assert progress.iteration_time == pytest.approx(3)


def test_a_resumed_training_shows_this_run_too():
    progress = TrainingProgress(start_iter=1500, end_iter=3000, clock=_Clock())
    progress.start_iteration(1649)
    assert progress.header() == "Iteration 1650/3000 (55.0%), this run 150/1500"


def test_finish_time_has_the_date_only_on_another_day():
    clock = _Clock()
    progress = TrainingProgress(start_iter=0, end_iter=2, clock=clock)
    progress.start_iteration(0)
    clock.now += 1
    assert len(progress.finish_time()) == len("12:34")
    clock.now += 3 * 24 * 3600
    assert len(progress.finish_time()) == len("2026-12-27 12:34")


def test_report_aligns_the_names_and_skips_empty_sections():
    lines = format_report("Title", [{"a": "1", "long name": "2"}, {}]).splitlines()
    assert lines[1] == " Title"
    assert lines[3:5] == [" | a:         1", " | long name: 2"]
    assert len(lines) == 6


def _runner() -> BehaviorCloningRunner:
    runner = object.__new__(BehaviorCloningRunner)
    runner.device = th.device("cpu")
    runner.logger = SimpleNamespace(
        rewbuffer=deque([1.0, 3.0]), lenbuffer=deque([10, 20])
    )
    runner._best_model_iter = 7
    runner._best_model_score = (0.5, 1.0)
    return runner


def _print(runner: BehaviorCloningRunner, progress: TrainingProgress | None) -> None:
    runner._print_iteration(
        it=11,
        losses={"action": 0.25, "pose": 0.0, "latent pose": 0.5},
        current_lr=1e-3,
        fps=1234.5,
        forward_time=1.0,
        backward_time=2.0,
        bc_stats={"teacher_intervention_rate": 0.125, "latent_pose_pos_err_cm": 1.5},
        episode_metrics={"success_rate": 0.75},
        progress=progress,
    )


def test_the_iteration_in_the_console(capsys):
    clock = _Clock()
    progress = TrainingProgress(start_iter=0, end_iter=20, clock=clock)
    for it in range(12):
        progress.start_iteration(it)
        clock.now += 30
    _print(_runner(), progress)
    out = capsys.readouterr().out
    assert "Iteration 12/20 (60.0%)" in out
    assert "0:04:00, ends at" in out  # 8 iterations of 30 s
    assert "0:06:00" in out  # elapsed
    assert "Loss total" in out and "0.750000" in out
    assert "Loss pose" not in out  # not in use
    assert "75.0%" in out and "12.5%" in out and "1.50 cm" in out
    assert "iteration 7" in out


def test_the_iteration_without_the_progress_and_episodes(capsys):
    runner = _runner()
    runner.logger.rewbuffer.clear()
    runner._best_model_iter = -1
    _print(runner, None)
    out = capsys.readouterr().out
    assert "Iteration 12" in out and "ETA" not in out
    assert "Mean reward" not in out and "Best model" not in out
